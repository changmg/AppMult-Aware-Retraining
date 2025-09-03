/////////////////////////////////////////////////////////////
// Created by: Synopsys DC Ultra(TM) in wire load mode
// Version   : O-2018.06-SP1
// Date      : Mon Sep  1 19:33:52 2025
/////////////////////////////////////////////////////////////


module mult_8x8_seq ( clk, in, w, out );
  input [7:0] in;
  input [7:0] w;
  output [15:0] out;
  input clk;
  wire   n108, n109, n110, n111, n112, n113, n114, n115, n116, n117, n118,
         n119, n120, n121, n122, n123, n124, n125, n126, n127, n128, n129,
         n130, n131, n132, n133, n134, n135, n136, n137, n138, n139, n140,
         n141, n142, n143, n144, n145, n146, n147, n148, n149, n150, n151,
         n152, n153, n154, n155, n156, n157, n158, n159, n160, n161, n162,
         n163, n164, n165, n166, n167, n168, n169, n170, n171, n172, n173,
         n174, n175, n176, n177, n178, n179, n180, n181, n182, n183, n184,
         n185, n186, n187, n188, n189, n190, n191, n192, n193, n194, n195,
         n196, n197, n198, n199, n200, n201, n202, n203, n204, n205, n206,
         n207, n208, n209, n210, n211, n212, n213, n214, n215, n216, n217,
         n218, n219, n220, n221, n222, n223, n224, n225, n226, n227, n228,
         n229, n230, n231, n232, n233, n234, n235, n236, n237, n238, n239,
         n240, n241, n242, n243, n244, n245, n246, n247, n248;
  wire   [7:0] in_reg;
  wire   [7:0] w_reg;
  assign out[7] = out[6];
  assign out[8] = out[5];
  assign out[3] = out[2];

  DFFHQNx1_ASAP7_75t_R \in_reg_reg[6]  ( .D(n134), .CLK(clk), .QN(in_reg[6])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[5]  ( .D(n133), .CLK(clk), .QN(in_reg[5])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[4]  ( .D(n132), .CLK(clk), .QN(in_reg[4])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[3]  ( .D(n131), .CLK(clk), .QN(in_reg[3])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[2]  ( .D(n130), .CLK(clk), .QN(in_reg[2])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[1]  ( .D(n129), .CLK(clk), .QN(in_reg[1])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[0]  ( .D(n128), .CLK(clk), .QN(in_reg[0])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[7]  ( .D(n127), .CLK(clk), .QN(w_reg[7]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[6]  ( .D(n126), .CLK(clk), .QN(w_reg[6]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[5]  ( .D(n125), .CLK(clk), .QN(w_reg[5]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[4]  ( .D(n124), .CLK(clk), .QN(w_reg[4]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[3]  ( .D(n123), .CLK(clk), .QN(w_reg[3]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[2]  ( .D(n122), .CLK(clk), .QN(w_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[1]  ( .D(n121), .CLK(clk), .QN(w_reg[1]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[0]  ( .D(n120), .CLK(clk), .QN(w_reg[0]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[15]  ( .D(n119), .CLK(clk), .QN(out[15]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[14]  ( .D(n118), .CLK(clk), .QN(out[14]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[13]  ( .D(n136), .CLK(clk), .QN(out[13]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[12]  ( .D(n117), .CLK(clk), .QN(out[12]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[11]  ( .D(n116), .CLK(clk), .QN(out[11]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[10]  ( .D(n115), .CLK(clk), .QN(out[10]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[9]  ( .D(n114), .CLK(clk), .QN(out[9]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[6]  ( .D(n113), .CLK(clk), .QN(out[6]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[5]  ( .D(n112), .CLK(clk), .QN(out[5]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[4]  ( .D(n111), .CLK(clk), .QN(out[4]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[2]  ( .D(n110), .CLK(clk), .QN(out[2]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[1]  ( .D(n109), .CLK(clk), .QN(out[1]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[0]  ( .D(n108), .CLK(clk), .QN(out[0]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[7]  ( .D(n135), .CLK(clk), .QN(in_reg[7])
         );
  AOI22xp33_ASAP7_75t_R U139 ( .A1(in_reg[5]), .A2(w_reg[4]), .B1(w_reg[5]), 
        .B2(in_reg[4]), .Y(n165) );
  OAI22xp33_ASAP7_75t_R U140 ( .A1(n165), .A2(n164), .B1(n179), .B2(n163), .Y(
        n184) );
  AOI21xp33_ASAP7_75t_R U141 ( .A1(in_reg[4]), .A2(w_reg[6]), .B(n161), .Y(
        n183) );
  AOI22xp33_ASAP7_75t_R U142 ( .A1(in_reg[5]), .A2(w_reg[2]), .B1(in_reg[4]), 
        .B2(w_reg[3]), .Y(n140) );
  AOI21xp33_ASAP7_75t_R U143 ( .A1(in_reg[7]), .A2(w_reg[1]), .B(n139), .Y(
        n147) );
  OAI21xp33_ASAP7_75t_R U144 ( .A1(n183), .A2(n162), .B(n182), .Y(n186) );
  OAI21xp33_ASAP7_75t_R U145 ( .A1(n183), .A2(n182), .B(n181), .Y(n198) );
  AOI22xp33_ASAP7_75t_R U146 ( .A1(w_reg[6]), .A2(in_reg[7]), .B1(in_reg[6]), 
        .B2(w_reg[7]), .Y(n211) );
  OAI21xp33_ASAP7_75t_R U147 ( .A1(n216), .A2(n215), .B(n214), .Y(n230) );
  AOI22xp33_ASAP7_75t_R U148 ( .A1(w_reg[5]), .A2(in_reg[3]), .B1(w_reg[4]), 
        .B2(in_reg[4]), .Y(n141) );
  OAI21xp33_ASAP7_75t_R U149 ( .A1(n177), .A2(n156), .B(n155), .Y(n157) );
  AOI22xp33_ASAP7_75t_R U150 ( .A1(w_reg[6]), .A2(in_reg[3]), .B1(w_reg[7]), 
        .B2(in_reg[2]), .Y(n155) );
  AOI22xp33_ASAP7_75t_R U151 ( .A1(n233), .A2(n232), .B1(n231), .B2(n230), .Y(
        n244) );
  OAI21xp33_ASAP7_75t_R U152 ( .A1(n215), .A2(n143), .B(n110), .Y(n137) );
  OAI21xp33_ASAP7_75t_R U153 ( .A1(n190), .A2(n143), .B(n142), .Y(n144) );
  AOI22xp33_ASAP7_75t_R U154 ( .A1(in_reg[7]), .A2(w_reg[0]), .B1(w_reg[7]), 
        .B2(in_reg[0]), .Y(n138) );
  OAI21xp33_ASAP7_75t_R U155 ( .A1(n158), .A2(n157), .B(n173), .Y(n114) );
  OAI21xp33_ASAP7_75t_R U156 ( .A1(n176), .A2(n175), .B(n248), .Y(n115) );
  AOI21xp33_ASAP7_75t_R U157 ( .A1(n240), .A2(n239), .B(n238), .Y(n241) );
  INVxp33_ASAP7_75t_R U158 ( .A(in[7]), .Y(n135) );
  INVxp33_ASAP7_75t_R U159 ( .A(in[5]), .Y(n133) );
  INVxp33_ASAP7_75t_R U160 ( .A(in[4]), .Y(n132) );
  INVxp33_ASAP7_75t_R U161 ( .A(in[3]), .Y(n131) );
  INVxp33_ASAP7_75t_R U162 ( .A(in[2]), .Y(n130) );
  INVxp33_ASAP7_75t_R U163 ( .A(in[1]), .Y(n129) );
  INVxp33_ASAP7_75t_R U164 ( .A(in[0]), .Y(n128) );
  INVxp33_ASAP7_75t_R U165 ( .A(w[7]), .Y(n127) );
  INVxp33_ASAP7_75t_R U166 ( .A(w[6]), .Y(n126) );
  INVxp33_ASAP7_75t_R U167 ( .A(w[5]), .Y(n125) );
  INVxp33_ASAP7_75t_R U168 ( .A(w[4]), .Y(n124) );
  INVxp33_ASAP7_75t_R U169 ( .A(w[3]), .Y(n123) );
  INVxp33_ASAP7_75t_R U170 ( .A(w[2]), .Y(n122) );
  INVxp33_ASAP7_75t_R U171 ( .A(w[1]), .Y(n121) );
  INVxp33_ASAP7_75t_R U172 ( .A(in[6]), .Y(n134) );
  INVxp33_ASAP7_75t_R U173 ( .A(w[0]), .Y(n120) );
  AOI22xp33_ASAP7_75t_R U174 ( .A1(w_reg[5]), .A2(in_reg[2]), .B1(w_reg[4]), 
        .B2(in_reg[3]), .Y(n110) );
  INVxp33_ASAP7_75t_R U175 ( .A(w_reg[6]), .Y(n215) );
  INVxp33_ASAP7_75t_R U176 ( .A(in_reg[1]), .Y(n143) );
  AOI21xp33_ASAP7_75t_R U177 ( .A1(in_reg[6]), .A2(w_reg[1]), .B(n137), .Y(
        n111) );
  AND2x2_ASAP7_75t_R U178 ( .A(n111), .B(n138), .Y(n113) );
  NAND2xp33_ASAP7_75t_R U179 ( .A(in_reg[6]), .B(w_reg[2]), .Y(n163) );
  INVxp33_ASAP7_75t_R U180 ( .A(n163), .Y(n139) );
  NAND2xp33_ASAP7_75t_R U181 ( .A(w_reg[6]), .B(in_reg[2]), .Y(n142) );
  NAND2xp33_ASAP7_75t_R U182 ( .A(n140), .B(n142), .Y(n148) );
  HAxp5_ASAP7_75t_R U183 ( .A(n147), .B(n148), .SN(n146) );
  NAND2xp33_ASAP7_75t_R U184 ( .A(in_reg[5]), .B(w_reg[3]), .Y(n156) );
  NAND2xp33_ASAP7_75t_R U185 ( .A(n141), .B(n156), .Y(n145) );
  NAND2xp33_ASAP7_75t_R U186 ( .A(n146), .B(n145), .Y(n150) );
  INVxp33_ASAP7_75t_R U187 ( .A(w_reg[7]), .Y(n190) );
  O2A1O1Ixp33_ASAP7_75t_R U188 ( .A1(n146), .A2(n145), .B(n150), .C(n144), .Y(
        n112) );
  INVxp33_ASAP7_75t_R U189 ( .A(n147), .Y(n149) );
  NAND2xp33_ASAP7_75t_R U190 ( .A(n149), .B(n148), .Y(n151) );
  NAND2xp33_ASAP7_75t_R U191 ( .A(n151), .B(n150), .Y(n171) );
  INVxp33_ASAP7_75t_R U192 ( .A(n171), .Y(n154) );
  INVxp33_ASAP7_75t_R U193 ( .A(in_reg[6]), .Y(n153) );
  INVxp33_ASAP7_75t_R U194 ( .A(w_reg[3]), .Y(n152) );
  NAND2xp33_ASAP7_75t_R U195 ( .A(in_reg[7]), .B(w_reg[2]), .Y(n164) );
  OAI211xp5_ASAP7_75t_R U196 ( .A1(n153), .A2(n152), .B(n165), .C(n164), .Y(
        n172) );
  HAxp5_ASAP7_75t_R U197 ( .A(n154), .B(n172), .SN(n158) );
  NAND2xp33_ASAP7_75t_R U198 ( .A(in_reg[6]), .B(w_reg[4]), .Y(n177) );
  NAND2xp33_ASAP7_75t_R U199 ( .A(n158), .B(n157), .Y(n173) );
  INVxp33_ASAP7_75t_R U200 ( .A(w_reg[4]), .Y(n160) );
  NAND2xp33_ASAP7_75t_R U201 ( .A(in_reg[5]), .B(w_reg[5]), .Y(n178) );
  NAND3xp33_ASAP7_75t_R U202 ( .A(in_reg[6]), .B(w_reg[5]), .C(w_reg[3]), .Y(
        n159) );
  INVxp33_ASAP7_75t_R U203 ( .A(in_reg[4]), .Y(n191) );
  O2A1O1Ixp33_ASAP7_75t_R U204 ( .A1(n160), .A2(n178), .B(n159), .C(n191), .Y(
        n161) );
  NAND2xp33_ASAP7_75t_R U205 ( .A(w_reg[6]), .B(n161), .Y(n181) );
  INVxp33_ASAP7_75t_R U206 ( .A(n181), .Y(n162) );
  NAND2xp33_ASAP7_75t_R U207 ( .A(w_reg[7]), .B(in_reg[3]), .Y(n182) );
  INVxp33_ASAP7_75t_R U208 ( .A(n186), .Y(n170) );
  NAND2xp33_ASAP7_75t_R U209 ( .A(in_reg[7]), .B(w_reg[3]), .Y(n179) );
  INVxp33_ASAP7_75t_R U210 ( .A(n177), .Y(n167) );
  NAND4xp25_ASAP7_75t_R U211 ( .A(in_reg[6]), .B(in_reg[7]), .C(w_reg[4]), .D(
        w_reg[3]), .Y(n166) );
  A2O1A1Ixp33_ASAP7_75t_R U212 ( .A1(w_reg[3]), .A2(in_reg[7]), .B(n167), .C(
        n166), .Y(n168) );
  XOR2xp5_ASAP7_75t_R U213 ( .A(n178), .B(n168), .Y(n185) );
  INVxp33_ASAP7_75t_R U214 ( .A(n185), .Y(n169) );
  HAxp5_ASAP7_75t_R U215 ( .A(n184), .B(n169), .SN(n187) );
  HAxp5_ASAP7_75t_R U216 ( .A(n170), .B(n187), .SN(n176) );
  NAND2xp33_ASAP7_75t_R U217 ( .A(n172), .B(n171), .Y(n174) );
  NAND2xp33_ASAP7_75t_R U218 ( .A(n174), .B(n173), .Y(n175) );
  NAND2xp33_ASAP7_75t_R U219 ( .A(n176), .B(n175), .Y(n248) );
  MAJIxp5_ASAP7_75t_R U220 ( .A(n179), .B(n178), .C(n177), .Y(n203) );
  NAND2xp33_ASAP7_75t_R U221 ( .A(w_reg[6]), .B(in_reg[5]), .Y(n180) );
  XOR2xp5_ASAP7_75t_R U222 ( .A(n203), .B(n180), .Y(n108) );
  INVxp33_ASAP7_75t_R U223 ( .A(n198), .Y(n195) );
  NAND2xp33_ASAP7_75t_R U224 ( .A(n185), .B(n184), .Y(n189) );
  NAND2xp33_ASAP7_75t_R U225 ( .A(n187), .B(n186), .Y(n188) );
  NAND2xp33_ASAP7_75t_R U226 ( .A(n189), .B(n188), .Y(n196) );
  NOR3xp33_ASAP7_75t_R U227 ( .A(n190), .B(n191), .C(n108), .Y(n202) );
  O2A1O1Ixp33_ASAP7_75t_R U228 ( .A1(n191), .A2(n190), .B(n108), .C(n202), .Y(
        n204) );
  AND2x2_ASAP7_75t_R U229 ( .A(in_reg[6]), .B(w_reg[5]), .Y(n192) );
  NAND4xp25_ASAP7_75t_R U230 ( .A(in_reg[6]), .B(in_reg[7]), .C(w_reg[5]), .D(
        w_reg[4]), .Y(n216) );
  A2O1A1Ixp33_ASAP7_75t_R U231 ( .A1(in_reg[7]), .A2(w_reg[4]), .B(n192), .C(
        n216), .Y(n206) );
  HAxp5_ASAP7_75t_R U232 ( .A(n204), .B(n206), .SN(n197) );
  INVxp33_ASAP7_75t_R U233 ( .A(n197), .Y(n193) );
  HAxp5_ASAP7_75t_R U234 ( .A(n196), .B(n193), .SN(n199) );
  INVxp33_ASAP7_75t_R U235 ( .A(n199), .Y(n194) );
  HAxp5_ASAP7_75t_R U236 ( .A(n195), .B(n194), .SN(n247) );
  NOR2xp33_ASAP7_75t_R U237 ( .A(n248), .B(n247), .Y(n246) );
  NAND2xp33_ASAP7_75t_R U238 ( .A(n197), .B(n196), .Y(n201) );
  NAND2xp33_ASAP7_75t_R U239 ( .A(n199), .B(n198), .Y(n200) );
  NAND2xp33_ASAP7_75t_R U240 ( .A(n201), .B(n200), .Y(n217) );
  INVxp33_ASAP7_75t_R U241 ( .A(n217), .Y(n209) );
  AOI31xp33_ASAP7_75t_R U242 ( .A1(in_reg[5]), .A2(w_reg[6]), .A3(n203), .B(
        n202), .Y(n224) );
  INVxp33_ASAP7_75t_R U243 ( .A(n204), .Y(n205) );
  NOR2xp33_ASAP7_75t_R U244 ( .A(n206), .B(n205), .Y(n221) );
  NAND2xp33_ASAP7_75t_R U245 ( .A(w_reg[6]), .B(in_reg[6]), .Y(n242) );
  HAxp5_ASAP7_75t_R U246 ( .A(n242), .B(n216), .SN(n212) );
  NAND3xp33_ASAP7_75t_R U247 ( .A(n212), .B(w_reg[7]), .C(in_reg[5]), .Y(n207)
         );
  A2O1A1Ixp33_ASAP7_75t_R U248 ( .A1(in_reg[5]), .A2(w_reg[7]), .B(n212), .C(
        n207), .Y(n223) );
  NAND3xp33_ASAP7_75t_R U249 ( .A(in_reg[7]), .B(w_reg[5]), .C(n223), .Y(n229)
         );
  A2O1A1Ixp33_ASAP7_75t_R U250 ( .A1(w_reg[5]), .A2(in_reg[7]), .B(n223), .C(
        n229), .Y(n208) );
  HAxp5_ASAP7_75t_R U251 ( .A(n221), .B(n208), .SN(n226) );
  HAxp5_ASAP7_75t_R U252 ( .A(n224), .B(n226), .SN(n218) );
  HAxp5_ASAP7_75t_R U253 ( .A(n209), .B(n218), .SN(n210) );
  NAND2xp33_ASAP7_75t_R U254 ( .A(n246), .B(n210), .Y(n219) );
  OAI21xp33_ASAP7_75t_R U255 ( .A1(n246), .A2(n210), .B(n219), .Y(n117) );
  NAND2xp33_ASAP7_75t_R U256 ( .A(in_reg[7]), .B(w_reg[7]), .Y(n234) );
  NOR2xp33_ASAP7_75t_R U257 ( .A(n242), .B(n234), .Y(n235) );
  NOR2xp33_ASAP7_75t_R U258 ( .A(n211), .B(n235), .Y(n232) );
  HAxp5_ASAP7_75t_R U259 ( .A(n232), .B(n229), .SN(n231) );
  INVxp33_ASAP7_75t_R U260 ( .A(n212), .Y(n213) );
  NAND3xp33_ASAP7_75t_R U261 ( .A(w_reg[7]), .B(in_reg[5]), .C(n213), .Y(n214)
         );
  HAxp5_ASAP7_75t_R U262 ( .A(n231), .B(n230), .SN(n109) );
  NAND2xp33_ASAP7_75t_R U263 ( .A(n218), .B(n217), .Y(n220) );
  NAND2xp33_ASAP7_75t_R U264 ( .A(n220), .B(n219), .Y(n240) );
  AND2x2_ASAP7_75t_R U265 ( .A(in_reg[7]), .B(w_reg[5]), .Y(n222) );
  OAI211xp5_ASAP7_75t_R U266 ( .A1(n223), .A2(n222), .B(n221), .C(n229), .Y(
        n228) );
  INVxp33_ASAP7_75t_R U267 ( .A(n224), .Y(n225) );
  NAND2xp33_ASAP7_75t_R U268 ( .A(n226), .B(n225), .Y(n227) );
  NAND2xp33_ASAP7_75t_R U269 ( .A(n228), .B(n227), .Y(n239) );
  NOR2xp33_ASAP7_75t_R U270 ( .A(n240), .B(n239), .Y(n238) );
  NOR2xp33_ASAP7_75t_R U271 ( .A(n238), .B(n109), .Y(n245) );
  INVxp33_ASAP7_75t_R U272 ( .A(n229), .Y(n233) );
  INVxp33_ASAP7_75t_R U273 ( .A(n244), .Y(n237) );
  INVxp33_ASAP7_75t_R U274 ( .A(n234), .Y(n236) );
  O2A1O1Ixp33_ASAP7_75t_R U275 ( .A1(n245), .A2(n237), .B(n236), .C(n235), .Y(
        n119) );
  XOR2xp5_ASAP7_75t_R U276 ( .A(n241), .B(n109), .Y(n136) );
  NAND3xp33_ASAP7_75t_R U277 ( .A(in_reg[7]), .B(w_reg[7]), .C(n242), .Y(n243)
         );
  FAx1_ASAP7_75t_R U278 ( .A(n245), .B(n244), .CI(n243), .SN(n118) );
  AO21x1_ASAP7_75t_R U279 ( .A1(n248), .A2(n247), .B(n246), .Y(n116) );
endmodule

