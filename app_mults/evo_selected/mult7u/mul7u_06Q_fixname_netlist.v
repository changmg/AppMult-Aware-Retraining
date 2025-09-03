/////////////////////////////////////////////////////////////
// Created by: Synopsys DC Ultra(TM) in wire load mode
// Version   : O-2018.06-SP1
// Date      : Mon Sep  1 21:00:22 2025
/////////////////////////////////////////////////////////////


module mult_7x7_seq ( clk, in, w, out );
  input [6:0] in;
  input [6:0] w;
  output [13:0] out;
  input clk;
  wire   n112, n113, n114, n115, n116, n117, n118, n119, n120, n121, n122,
         n123, n124, n125, n126, n127, n128, n129, n130, n131, n132, n133,
         n134, n135, n136, n137, n138, n139, n140, n141, n142, n143, n144,
         n145, n146, n147, n148, n149, n150, n151, n152, n153, n154, n155,
         n156, n157, n158, n159, n160, n161, n162, n163, n164, n165, n166,
         n167, n168, n169, n170, n171, n172, n173, n174, n175, n176, n177,
         n178, n179, n180, n181, n182, n183, n184, n185, n186, n187, n188,
         n189, n190, n191, n192, n193, n194, n195, n196, n197, n198, n199,
         n200, n201, n202, n203, n204, n205, n206, n207, n208, n209, n210,
         n211, n212, n213, n214, n215, n216, n217, n218, n219, n220, n221,
         n222, n223, n224, n225, n226, n227, n228, n229, n230, n231, n232,
         n233, n234, n235, n236, n237, n238, n239, n240, n241, n242, n243,
         n244, n245, n246, n247, n248, n249;
  wire   [6:0] in_reg;
  wire   [6:0] w_reg;

  DFFHQNx1_ASAP7_75t_R \in_reg_reg[6]  ( .D(n132), .CLK(clk), .QN(in_reg[6])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[4]  ( .D(n130), .CLK(clk), .QN(in_reg[4])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[3]  ( .D(n129), .CLK(clk), .QN(in_reg[3])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[2]  ( .D(n128), .CLK(clk), .QN(in_reg[2])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[1]  ( .D(n127), .CLK(clk), .QN(in_reg[1])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[0]  ( .D(n126), .CLK(clk), .QN(in_reg[0])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[5]  ( .D(n124), .CLK(clk), .QN(w_reg[5]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[4]  ( .D(n123), .CLK(clk), .QN(w_reg[4]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[3]  ( .D(n122), .CLK(clk), .QN(w_reg[3]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[2]  ( .D(n121), .CLK(clk), .QN(w_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[1]  ( .D(n120), .CLK(clk), .QN(w_reg[1]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[0]  ( .D(n119), .CLK(clk), .QN(w_reg[0]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[13]  ( .D(n118), .CLK(clk), .QN(out[13]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[12]  ( .D(n134), .CLK(clk), .QN(out[12]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[11]  ( .D(n137), .CLK(clk), .QN(out[11]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[10]  ( .D(n117), .CLK(clk), .QN(out[10]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[9]  ( .D(n116), .CLK(clk), .QN(out[9]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[8]  ( .D(n133), .CLK(clk), .QN(out[8]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[7]  ( .D(n135), .CLK(clk), .QN(out[7]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[6]  ( .D(n115), .CLK(clk), .QN(out[6]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[5]  ( .D(n138), .CLK(clk), .QN(out[5]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[4]  ( .D(n114), .CLK(clk), .QN(out[4]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[3]  ( .D(n113), .CLK(clk), .QN(out[3]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[2]  ( .D(n139), .CLK(clk), .QN(out[2]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[1]  ( .D(n112), .CLK(clk), .QN(out[1]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[0]  ( .D(n136), .CLK(clk), .QN(out[0]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[5]  ( .D(n131), .CLK(clk), .QN(in_reg[5])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[6]  ( .D(n125), .CLK(clk), .QN(w_reg[6]) );
  AOI22xp33_ASAP7_75t_R U142 ( .A1(w_reg[2]), .A2(in_reg[4]), .B1(w_reg[5]), 
        .B2(in_reg[1]), .Y(n151) );
  OAI21xp33_ASAP7_75t_R U143 ( .A1(n171), .A2(n216), .B(n170), .Y(n201) );
  OAI21xp33_ASAP7_75t_R U144 ( .A1(n161), .A2(n160), .B(n139), .Y(n208) );
  AOI22xp33_ASAP7_75t_R U145 ( .A1(in_reg[6]), .A2(n202), .B1(w_reg[3]), .B2(
        n201), .Y(n215) );
  OAI21xp33_ASAP7_75t_R U146 ( .A1(n186), .A2(n190), .B(n139), .Y(n189) );
  OAI22xp33_ASAP7_75t_R U147 ( .A1(n217), .A2(n216), .B1(n215), .B2(n214), .Y(
        n232) );
  OAI21xp33_ASAP7_75t_R U148 ( .A1(n194), .A2(n193), .B(n228), .Y(n116) );
  OAI21xp33_ASAP7_75t_R U149 ( .A1(n239), .A2(n238), .B(n237), .Y(n117) );
  INVxp33_ASAP7_75t_R U150 ( .A(w[6]), .Y(n125) );
  INVxp33_ASAP7_75t_R U151 ( .A(in[5]), .Y(n131) );
  INVxp33_ASAP7_75t_R U152 ( .A(in[4]), .Y(n130) );
  INVxp33_ASAP7_75t_R U153 ( .A(in[3]), .Y(n129) );
  INVxp33_ASAP7_75t_R U154 ( .A(in[2]), .Y(n128) );
  INVxp33_ASAP7_75t_R U155 ( .A(w[4]), .Y(n123) );
  INVxp33_ASAP7_75t_R U156 ( .A(in[6]), .Y(n132) );
  INVxp33_ASAP7_75t_R U157 ( .A(w[2]), .Y(n121) );
  INVxp33_ASAP7_75t_R U158 ( .A(in[1]), .Y(n127) );
  INVxp33_ASAP7_75t_R U159 ( .A(in[0]), .Y(n126) );
  INVxp33_ASAP7_75t_R U160 ( .A(w[5]), .Y(n124) );
  INVxp33_ASAP7_75t_R U161 ( .A(w[0]), .Y(n119) );
  INVxp33_ASAP7_75t_R U162 ( .A(w[3]), .Y(n122) );
  INVxp33_ASAP7_75t_R U163 ( .A(w[1]), .Y(n120) );
  NAND2xp33_ASAP7_75t_R U164 ( .A(w_reg[0]), .B(in_reg[0]), .Y(n138) );
  NAND4xp25_ASAP7_75t_R U165 ( .A(in_reg[6]), .B(w_reg[6]), .C(w_reg[0]), .D(
        in_reg[0]), .Y(n112) );
  NAND2xp33_ASAP7_75t_R U166 ( .A(in_reg[4]), .B(w_reg[4]), .Y(n114) );
  NAND3xp33_ASAP7_75t_R U167 ( .A(in_reg[5]), .B(w_reg[2]), .C(w_reg[1]), .Y(
        n171) );
  NOR2xp33_ASAP7_75t_R U168 ( .A(in_reg[6]), .B(n171), .Y(n153) );
  INVxp33_ASAP7_75t_R U169 ( .A(in_reg[6]), .Y(n216) );
  INVxp33_ASAP7_75t_R U170 ( .A(in_reg[5]), .Y(n196) );
  AOI332xp33_ASAP7_75t_R U171 ( .A1(n216), .A2(in_reg[5]), .A3(w_reg[1]), .B1(
        w_reg[1]), .B2(in_reg[6]), .B3(n196), .C1(in_reg[5]), .C2(w_reg[2]), 
        .Y(n140) );
  OR2x2_ASAP7_75t_R U172 ( .A(n153), .B(n140), .Y(n150) );
  HAxp5_ASAP7_75t_R U173 ( .A(n151), .B(n150), .SN(n142) );
  NAND3xp33_ASAP7_75t_R U174 ( .A(n142), .B(w_reg[3]), .C(in_reg[4]), .Y(n141)
         );
  A2O1A1Ixp33_ASAP7_75t_R U175 ( .A1(in_reg[4]), .A2(w_reg[3]), .B(n142), .C(
        n141), .Y(n144) );
  A2O1A1Ixp33_ASAP7_75t_R U176 ( .A1(w_reg[4]), .A2(in_reg[2]), .B(in_reg[3]), 
        .C(w_reg[3]), .Y(n146) );
  HAxp5_ASAP7_75t_R U177 ( .A(n144), .B(n146), .SN(n155) );
  NAND3xp33_ASAP7_75t_R U178 ( .A(in_reg[3]), .B(w_reg[4]), .C(n155), .Y(n136)
         );
  NAND2xp33_ASAP7_75t_R U179 ( .A(w_reg[5]), .B(in_reg[2]), .Y(n113) );
  INVxp33_ASAP7_75t_R U180 ( .A(w_reg[3]), .Y(n173) );
  INVxp33_ASAP7_75t_R U181 ( .A(in_reg[4]), .Y(n143) );
  NOR3xp33_ASAP7_75t_R U182 ( .A(n173), .B(n143), .C(n142), .Y(n148) );
  INVxp33_ASAP7_75t_R U183 ( .A(n144), .Y(n145) );
  NOR2xp33_ASAP7_75t_R U184 ( .A(n146), .B(n145), .Y(n147) );
  NOR2xp33_ASAP7_75t_R U185 ( .A(n148), .B(n147), .Y(n174) );
  A2O1A1Ixp33_ASAP7_75t_R U186 ( .A1(in_reg[5]), .A2(w_reg[1]), .B(w_reg[2]), 
        .C(n171), .Y(n149) );
  OR2x2_ASAP7_75t_R U187 ( .A(n216), .B(n149), .Y(n168) );
  NOR2xp33_ASAP7_75t_R U188 ( .A(n151), .B(n150), .Y(n152) );
  NOR2xp33_ASAP7_75t_R U189 ( .A(n153), .B(n152), .Y(n169) );
  HAxp5_ASAP7_75t_R U190 ( .A(n168), .B(n169), .SN(n172) );
  NAND3xp33_ASAP7_75t_R U191 ( .A(n172), .B(in_reg[5]), .C(w_reg[3]), .Y(n154)
         );
  A2O1A1Ixp33_ASAP7_75t_R U192 ( .A1(w_reg[3]), .A2(in_reg[5]), .B(n172), .C(
        n154), .Y(n176) );
  HAxp5_ASAP7_75t_R U193 ( .A(n174), .B(n176), .SN(n162) );
  HAxp5_ASAP7_75t_R U194 ( .A(n162), .B(n114), .SN(n164) );
  OAI211xp5_ASAP7_75t_R U195 ( .A1(in_reg[3]), .A2(n173), .B(w_reg[4]), .C(
        in_reg[2]), .Y(n159) );
  A2O1A1Ixp33_ASAP7_75t_R U196 ( .A1(w_reg[4]), .A2(in_reg[3]), .B(n155), .C(
        n136), .Y(n158) );
  OR2x2_ASAP7_75t_R U197 ( .A(n159), .B(n158), .Y(n156) );
  NAND2xp33_ASAP7_75t_R U198 ( .A(n136), .B(n156), .Y(n165) );
  HAxp5_ASAP7_75t_R U199 ( .A(n164), .B(n165), .SN(n161) );
  NAND3xp33_ASAP7_75t_R U200 ( .A(n161), .B(w_reg[5]), .C(in_reg[3]), .Y(n157)
         );
  A2O1A1Ixp33_ASAP7_75t_R U201 ( .A1(in_reg[3]), .A2(w_reg[5]), .B(n161), .C(
        n157), .Y(n186) );
  HAxp5_ASAP7_75t_R U202 ( .A(n159), .B(n158), .SN(n191) );
  NOR2xp33_ASAP7_75t_R U203 ( .A(n113), .B(n191), .Y(n190) );
  NAND2xp33_ASAP7_75t_R U204 ( .A(n186), .B(n190), .Y(n139) );
  NAND2xp33_ASAP7_75t_R U205 ( .A(w_reg[5]), .B(in_reg[3]), .Y(n160) );
  INVxp33_ASAP7_75t_R U206 ( .A(n162), .Y(n163) );
  NOR2xp33_ASAP7_75t_R U207 ( .A(n114), .B(n163), .Y(n167) );
  AND2x2_ASAP7_75t_R U208 ( .A(n165), .B(n164), .Y(n166) );
  NOR2xp33_ASAP7_75t_R U209 ( .A(n167), .B(n166), .Y(n198) );
  OR2x2_ASAP7_75t_R U210 ( .A(n169), .B(n168), .Y(n170) );
  INVxp33_ASAP7_75t_R U211 ( .A(n201), .Y(n180) );
  OR3x1_ASAP7_75t_R U212 ( .A(n196), .B(n173), .C(n172), .Y(n178) );
  INVxp33_ASAP7_75t_R U213 ( .A(n174), .Y(n175) );
  NAND2xp33_ASAP7_75t_R U214 ( .A(n176), .B(n175), .Y(n177) );
  NAND2xp33_ASAP7_75t_R U215 ( .A(n178), .B(n177), .Y(n202) );
  NAND2xp33_ASAP7_75t_R U216 ( .A(in_reg[6]), .B(w_reg[3]), .Y(n179) );
  FAx1_ASAP7_75t_R U217 ( .A(n180), .B(n202), .CI(n179), .SN(n195) );
  NAND2xp33_ASAP7_75t_R U218 ( .A(in_reg[5]), .B(w_reg[4]), .Y(n181) );
  HAxp5_ASAP7_75t_R U219 ( .A(n195), .B(n181), .SN(n197) );
  INVxp33_ASAP7_75t_R U220 ( .A(n197), .Y(n182) );
  HAxp5_ASAP7_75t_R U221 ( .A(n198), .B(n182), .SN(n207) );
  NAND2xp33_ASAP7_75t_R U222 ( .A(w_reg[5]), .B(in_reg[4]), .Y(n183) );
  HAxp5_ASAP7_75t_R U223 ( .A(n207), .B(n183), .SN(n209) );
  INVxp33_ASAP7_75t_R U224 ( .A(n209), .Y(n184) );
  HAxp5_ASAP7_75t_R U225 ( .A(n208), .B(n184), .SN(n227) );
  NAND2xp33_ASAP7_75t_R U226 ( .A(w_reg[6]), .B(in_reg[3]), .Y(n185) );
  HAxp5_ASAP7_75t_R U227 ( .A(n227), .B(n185), .SN(n194) );
  INVxp33_ASAP7_75t_R U228 ( .A(n189), .Y(n187) );
  NAND3xp33_ASAP7_75t_R U229 ( .A(w_reg[6]), .B(in_reg[2]), .C(n187), .Y(n192)
         );
  NAND3xp33_ASAP7_75t_R U230 ( .A(n189), .B(w_reg[6]), .C(in_reg[2]), .Y(n188)
         );
  A2O1A1Ixp33_ASAP7_75t_R U231 ( .A1(in_reg[2]), .A2(w_reg[6]), .B(n189), .C(
        n188), .Y(n236) );
  AO21x1_ASAP7_75t_R U232 ( .A1(n113), .A2(n191), .B(n190), .Y(n244) );
  NAND2xp33_ASAP7_75t_R U233 ( .A(w_reg[6]), .B(in_reg[1]), .Y(n243) );
  MAJIxp5_ASAP7_75t_R U234 ( .A(n112), .B(n244), .C(n243), .Y(n235) );
  NAND2xp33_ASAP7_75t_R U235 ( .A(n236), .B(n235), .Y(n234) );
  NAND2xp33_ASAP7_75t_R U236 ( .A(n192), .B(n234), .Y(n193) );
  NAND2xp33_ASAP7_75t_R U237 ( .A(n194), .B(n193), .Y(n228) );
  INVxp33_ASAP7_75t_R U238 ( .A(w_reg[4]), .Y(n214) );
  NOR3xp33_ASAP7_75t_R U239 ( .A(n196), .B(n214), .C(n195), .Y(n200) );
  NOR2xp33_ASAP7_75t_R U240 ( .A(n198), .B(n197), .Y(n199) );
  NOR2xp33_ASAP7_75t_R U241 ( .A(n200), .B(n199), .Y(n217) );
  NAND2xp33_ASAP7_75t_R U242 ( .A(w_reg[4]), .B(in_reg[6]), .Y(n203) );
  FAx1_ASAP7_75t_R U243 ( .A(n217), .B(n215), .CI(n203), .SN(n204) );
  NAND3xp33_ASAP7_75t_R U244 ( .A(in_reg[5]), .B(w_reg[5]), .C(n204), .Y(n213)
         );
  INVxp33_ASAP7_75t_R U245 ( .A(n204), .Y(n206) );
  NAND3xp33_ASAP7_75t_R U246 ( .A(n206), .B(in_reg[5]), .C(w_reg[5]), .Y(n205)
         );
  A2O1A1Ixp33_ASAP7_75t_R U247 ( .A1(w_reg[5]), .A2(in_reg[5]), .B(n206), .C(
        n205), .Y(n223) );
  NAND3xp33_ASAP7_75t_R U248 ( .A(w_reg[5]), .B(in_reg[4]), .C(n207), .Y(n211)
         );
  NAND2xp33_ASAP7_75t_R U249 ( .A(n209), .B(n208), .Y(n210) );
  NAND2xp33_ASAP7_75t_R U250 ( .A(n211), .B(n210), .Y(n222) );
  NAND2xp33_ASAP7_75t_R U251 ( .A(n223), .B(n222), .Y(n212) );
  NAND2xp33_ASAP7_75t_R U252 ( .A(n213), .B(n212), .Y(n233) );
  NAND2xp33_ASAP7_75t_R U253 ( .A(in_reg[6]), .B(w_reg[5]), .Y(n218) );
  FAx1_ASAP7_75t_R U254 ( .A(n233), .B(n218), .CI(n232), .SN(n219) );
  NAND3xp33_ASAP7_75t_R U255 ( .A(w_reg[6]), .B(in_reg[5]), .C(n219), .Y(n231)
         );
  INVxp33_ASAP7_75t_R U256 ( .A(n219), .Y(n221) );
  NAND3xp33_ASAP7_75t_R U257 ( .A(n221), .B(w_reg[6]), .C(in_reg[5]), .Y(n220)
         );
  A2O1A1Ixp33_ASAP7_75t_R U258 ( .A1(in_reg[5]), .A2(w_reg[6]), .B(n221), .C(
        n220), .Y(n242) );
  XOR2xp5_ASAP7_75t_R U259 ( .A(n223), .B(n222), .Y(n224) );
  NAND3xp33_ASAP7_75t_R U260 ( .A(w_reg[6]), .B(in_reg[4]), .C(n224), .Y(n230)
         );
  INVxp33_ASAP7_75t_R U261 ( .A(n224), .Y(n226) );
  NAND3xp33_ASAP7_75t_R U262 ( .A(n226), .B(w_reg[6]), .C(in_reg[4]), .Y(n225)
         );
  A2O1A1Ixp33_ASAP7_75t_R U263 ( .A1(in_reg[4]), .A2(w_reg[6]), .B(n226), .C(
        n225), .Y(n239) );
  NAND3xp33_ASAP7_75t_R U264 ( .A(w_reg[6]), .B(in_reg[3]), .C(n227), .Y(n229)
         );
  NAND2xp33_ASAP7_75t_R U265 ( .A(n229), .B(n228), .Y(n238) );
  NAND2xp33_ASAP7_75t_R U266 ( .A(n239), .B(n238), .Y(n237) );
  NAND2xp33_ASAP7_75t_R U267 ( .A(n230), .B(n237), .Y(n241) );
  NAND2xp33_ASAP7_75t_R U268 ( .A(n242), .B(n241), .Y(n240) );
  NAND2xp33_ASAP7_75t_R U269 ( .A(n231), .B(n240), .Y(n247) );
  AO22x1_ASAP7_75t_R U270 ( .A1(n233), .A2(in_reg[6]), .B1(n232), .B2(w_reg[5]), .Y(n246) );
  AOI22xp33_ASAP7_75t_R U271 ( .A1(in_reg[6]), .A2(n247), .B1(w_reg[6]), .B2(
        n246), .Y(n118) );
  OAI21xp33_ASAP7_75t_R U272 ( .A1(n236), .A2(n235), .B(n234), .Y(n133) );
  OAI21xp33_ASAP7_75t_R U273 ( .A1(n242), .A2(n241), .B(n240), .Y(n137) );
  INVxp33_ASAP7_75t_R U274 ( .A(n112), .Y(n245) );
  FAx1_ASAP7_75t_R U275 ( .A(n245), .B(n244), .CI(n243), .SN(n135) );
  AND2x2_ASAP7_75t_R U276 ( .A(in_reg[6]), .B(w_reg[6]), .Y(n248) );
  FAx1_ASAP7_75t_R U277 ( .A(n248), .B(n247), .CI(n246), .SN(n134) );
  AND2x2_ASAP7_75t_R U278 ( .A(w_reg[6]), .B(in_reg[0]), .Y(n249) );
  A2O1A1Ixp33_ASAP7_75t_R U279 ( .A1(w_reg[0]), .A2(in_reg[6]), .B(n249), .C(
        n112), .Y(n115) );
endmodule

