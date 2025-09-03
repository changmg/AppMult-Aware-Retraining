/////////////////////////////////////////////////////////////
// Created by: Synopsys DC Ultra(TM) in wire load mode
// Version   : O-2018.06-SP1
// Date      : Fri Aug 15 21:08:14 2025
/////////////////////////////////////////////////////////////


module mult_8x8_seq ( clk, in, w, out );
  input [7:0] in;
  input [7:0] w;
  output [15:0] out;
  input clk;
  wire   n72, n73, n74, n75, n76, n77, n78, n79, n80, n81, n82, n83, n84, n85,
         n86, n87, n88, n89, n90, n91, n92, n93, \out[0] , n95, n96, n97, n98,
         n99, n100, n101, n102, n103, n104, n105, n106, n107, n108, n109, n110,
         n111, n112, n113, n114, n115, n116, n117, n118, n119, n120, n121,
         n122, n123, n124, n125, n126, n127, n128, n129, n130, n131, n132,
         n133, n134, n135, n136, n137, n138, n139, n140, n141, n142, n143,
         n144, n145, n146, n147, n148, n149, n150, n151, n152, n153, n154,
         n155, n156, n157, n158, n159, n160, n161, n162, n163;
  wire   [7:0] in_reg;
  wire   [7:0] w_reg;
  assign out[1] = out[8];
  assign out[9] = out[8];
  assign out[7] = \out[0] ;
  assign out[6] = \out[0] ;
  assign out[4] = \out[0] ;
  assign out[0] = \out[0] ;

  DFFHQNx1_ASAP7_75t_R \in_reg_reg[7]  ( .D(n90), .CLK(clk), .QN(in_reg[7]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[6]  ( .D(n89), .CLK(clk), .QN(in_reg[6]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[5]  ( .D(n88), .CLK(clk), .QN(in_reg[5]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[4]  ( .D(n87), .CLK(clk), .QN(in_reg[4]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[3]  ( .D(n86), .CLK(clk), .QN(in_reg[3]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[2]  ( .D(n85), .CLK(clk), .QN(in_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[7]  ( .D(n84), .CLK(clk), .QN(w_reg[7]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[5]  ( .D(n82), .CLK(clk), .QN(w_reg[5]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[4]  ( .D(n81), .CLK(clk), .QN(w_reg[4]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[3]  ( .D(n80), .CLK(clk), .QN(w_reg[3]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[2]  ( .D(n79), .CLK(clk), .QN(w_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[15]  ( .D(n93), .CLK(clk), .QN(out[15]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[14]  ( .D(n78), .CLK(clk), .QN(out[14]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[13]  ( .D(n77), .CLK(clk), .QN(out[13]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[12]  ( .D(n91), .CLK(clk), .QN(out[12]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[11]  ( .D(n76), .CLK(clk), .QN(out[11]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[10]  ( .D(n75), .CLK(clk), .QN(out[10]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[8]  ( .D(n92), .CLK(clk), .QN(out[8]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[5]  ( .D(n74), .CLK(clk), .QN(out[5]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[3]  ( .D(n73), .CLK(clk), .QN(out[3]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[2]  ( .D(n72), .CLK(clk), .QN(out[2]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[6]  ( .D(n83), .CLK(clk), .QN(w_reg[6]) );
  TIELOx1_ASAP7_75t_R U93 ( .L(\out[0] ) );
  OAI21xp33_ASAP7_75t_R U94 ( .A1(n107), .A2(n154), .B(n106), .Y(n135) );
  OAI21xp33_ASAP7_75t_R U95 ( .A1(n137), .A2(n154), .B(n136), .Y(n150) );
  OAI21xp33_ASAP7_75t_R U96 ( .A1(n129), .A2(n128), .B(n143), .Y(n91) );
  INVxp33_ASAP7_75t_R U97 ( .A(w[6]), .Y(n83) );
  INVxp33_ASAP7_75t_R U98 ( .A(in[4]), .Y(n87) );
  INVxp33_ASAP7_75t_R U99 ( .A(in[3]), .Y(n86) );
  INVxp33_ASAP7_75t_R U100 ( .A(in[2]), .Y(n85) );
  INVxp33_ASAP7_75t_R U101 ( .A(in[7]), .Y(n90) );
  INVxp33_ASAP7_75t_R U102 ( .A(in[6]), .Y(n89) );
  INVxp33_ASAP7_75t_R U103 ( .A(in[5]), .Y(n88) );
  INVxp33_ASAP7_75t_R U104 ( .A(w[4]), .Y(n81) );
  INVxp33_ASAP7_75t_R U105 ( .A(w[5]), .Y(n82) );
  INVxp33_ASAP7_75t_R U106 ( .A(w[2]), .Y(n79) );
  INVxp33_ASAP7_75t_R U107 ( .A(w[7]), .Y(n84) );
  INVxp33_ASAP7_75t_R U108 ( .A(w[3]), .Y(n80) );
  NAND2xp33_ASAP7_75t_R U109 ( .A(in_reg[5]), .B(w_reg[4]), .Y(n92) );
  NAND2xp33_ASAP7_75t_R U110 ( .A(in_reg[6]), .B(w_reg[4]), .Y(n74) );
  INVxp33_ASAP7_75t_R U111 ( .A(w_reg[7]), .Y(n154) );
  INVxp33_ASAP7_75t_R U112 ( .A(w_reg[6]), .Y(n97) );
  OAI221xp5_ASAP7_75t_R U113 ( .A1(w_reg[7]), .A2(w_reg[6]), .B1(n154), .B2(
        n97), .C(in_reg[3]), .Y(n96) );
  NAND3xp33_ASAP7_75t_R U114 ( .A(n96), .B(w_reg[7]), .C(in_reg[2]), .Y(n95)
         );
  A2O1A1Ixp33_ASAP7_75t_R U115 ( .A1(in_reg[2]), .A2(w_reg[7]), .B(n96), .C(
        n95), .Y(n100) );
  INVxp33_ASAP7_75t_R U116 ( .A(w_reg[5]), .Y(n142) );
  OAI221xp5_ASAP7_75t_R U117 ( .A1(w_reg[5]), .A2(w_reg[6]), .B1(n142), .B2(
        n97), .C(in_reg[4]), .Y(n98) );
  XOR2xp5_ASAP7_75t_R U118 ( .A(n100), .B(n98), .Y(n73) );
  NAND2xp33_ASAP7_75t_R U119 ( .A(w_reg[7]), .B(in_reg[4]), .Y(n72) );
  AO21x1_ASAP7_75t_R U120 ( .A1(w_reg[6]), .A2(n100), .B(w_reg[5]), .Y(n99) );
  OAI211xp5_ASAP7_75t_R U121 ( .A1(w_reg[6]), .A2(n100), .B(in_reg[4]), .C(n99), .Y(n107) );
  OAI211xp5_ASAP7_75t_R U122 ( .A1(w_reg[6]), .A2(in_reg[2]), .B(w_reg[7]), 
        .C(in_reg[3]), .Y(n105) );
  FAx1_ASAP7_75t_R U123 ( .A(n107), .B(n72), .CI(n105), .SN(n102) );
  AND3x1_ASAP7_75t_R U124 ( .A(w_reg[6]), .B(n102), .C(in_reg[5]), .Y(n104) );
  INVxp33_ASAP7_75t_R U125 ( .A(n73), .Y(n118) );
  NAND3xp33_ASAP7_75t_R U126 ( .A(w_reg[5]), .B(in_reg[5]), .C(n118), .Y(n117)
         );
  NAND3xp33_ASAP7_75t_R U127 ( .A(w_reg[6]), .B(n102), .C(in_reg[5]), .Y(n101)
         );
  A2O1A1Ixp33_ASAP7_75t_R U128 ( .A1(w_reg[6]), .A2(in_reg[5]), .B(n102), .C(
        n101), .Y(n112) );
  NOR2xp33_ASAP7_75t_R U129 ( .A(n117), .B(n112), .Y(n103) );
  NOR2xp33_ASAP7_75t_R U130 ( .A(n104), .B(n103), .Y(n137) );
  OR2x2_ASAP7_75t_R U131 ( .A(n72), .B(n105), .Y(n106) );
  INVxp33_ASAP7_75t_R U132 ( .A(n135), .Y(n109) );
  NAND2xp33_ASAP7_75t_R U133 ( .A(w_reg[7]), .B(in_reg[5]), .Y(n108) );
  FAx1_ASAP7_75t_R U134 ( .A(n137), .B(n109), .CI(n108), .SN(n130) );
  INVxp33_ASAP7_75t_R U135 ( .A(n130), .Y(n111) );
  NAND3xp33_ASAP7_75t_R U136 ( .A(w_reg[6]), .B(n111), .C(in_reg[6]), .Y(n110)
         );
  A2O1A1Ixp33_ASAP7_75t_R U137 ( .A1(w_reg[6]), .A2(in_reg[6]), .B(n111), .C(
        n110), .Y(n132) );
  INVxp33_ASAP7_75t_R U138 ( .A(n117), .Y(n113) );
  HAxp5_ASAP7_75t_R U139 ( .A(n113), .B(n112), .SN(n114) );
  NAND3xp33_ASAP7_75t_R U140 ( .A(in_reg[6]), .B(w_reg[5]), .C(n114), .Y(n120)
         );
  INVxp33_ASAP7_75t_R U141 ( .A(n114), .Y(n116) );
  NAND3xp33_ASAP7_75t_R U142 ( .A(n116), .B(in_reg[6]), .C(w_reg[5]), .Y(n115)
         );
  A2O1A1Ixp33_ASAP7_75t_R U143 ( .A1(w_reg[5]), .A2(in_reg[6]), .B(n116), .C(
        n115), .Y(n122) );
  NAND2xp33_ASAP7_75t_R U144 ( .A(in_reg[6]), .B(w_reg[2]), .Y(n162) );
  A2O1A1Ixp33_ASAP7_75t_R U145 ( .A1(in_reg[5]), .A2(w_reg[5]), .B(n118), .C(
        n117), .Y(n161) );
  MAJIxp5_ASAP7_75t_R U146 ( .A(n162), .B(n161), .C(n74), .Y(n124) );
  NAND2xp33_ASAP7_75t_R U147 ( .A(n122), .B(n124), .Y(n119) );
  NAND2xp33_ASAP7_75t_R U148 ( .A(n120), .B(n119), .Y(n131) );
  HAxp5_ASAP7_75t_R U149 ( .A(n132), .B(n131), .SN(n141) );
  NAND3xp33_ASAP7_75t_R U150 ( .A(n141), .B(in_reg[7]), .C(w_reg[5]), .Y(n121)
         );
  A2O1A1Ixp33_ASAP7_75t_R U151 ( .A1(w_reg[5]), .A2(in_reg[7]), .B(n141), .C(
        n121), .Y(n129) );
  INVxp33_ASAP7_75t_R U152 ( .A(n122), .Y(n123) );
  HAxp5_ASAP7_75t_R U153 ( .A(n124), .B(n123), .SN(n126) );
  NAND3xp33_ASAP7_75t_R U154 ( .A(in_reg[7]), .B(w_reg[4]), .C(n126), .Y(n127)
         );
  NAND2xp33_ASAP7_75t_R U155 ( .A(in_reg[7]), .B(w_reg[4]), .Y(n125) );
  HAxp5_ASAP7_75t_R U156 ( .A(n126), .B(n125), .SN(n160) );
  NAND3xp33_ASAP7_75t_R U157 ( .A(in_reg[7]), .B(n160), .C(w_reg[3]), .Y(n159)
         );
  NAND2xp33_ASAP7_75t_R U158 ( .A(n127), .B(n159), .Y(n128) );
  NAND2xp33_ASAP7_75t_R U159 ( .A(n129), .B(n128), .Y(n143) );
  NAND2xp33_ASAP7_75t_R U160 ( .A(w_reg[7]), .B(in_reg[6]), .Y(n138) );
  NAND3xp33_ASAP7_75t_R U161 ( .A(w_reg[6]), .B(in_reg[6]), .C(n130), .Y(n134)
         );
  NAND2xp33_ASAP7_75t_R U162 ( .A(n132), .B(n131), .Y(n133) );
  NAND2xp33_ASAP7_75t_R U163 ( .A(n134), .B(n133), .Y(n151) );
  NAND2xp33_ASAP7_75t_R U164 ( .A(n135), .B(in_reg[5]), .Y(n136) );
  FAx1_ASAP7_75t_R U165 ( .A(n138), .B(n151), .CI(n150), .SN(n147) );
  INVxp33_ASAP7_75t_R U166 ( .A(n147), .Y(n140) );
  NAND3xp33_ASAP7_75t_R U167 ( .A(n140), .B(in_reg[7]), .C(w_reg[6]), .Y(n139)
         );
  A2O1A1Ixp33_ASAP7_75t_R U168 ( .A1(w_reg[6]), .A2(in_reg[7]), .B(n140), .C(
        n139), .Y(n146) );
  INVxp33_ASAP7_75t_R U169 ( .A(in_reg[7]), .Y(n155) );
  OR3x1_ASAP7_75t_R U170 ( .A(n155), .B(n142), .C(n141), .Y(n144) );
  NAND2xp33_ASAP7_75t_R U171 ( .A(n144), .B(n143), .Y(n145) );
  NAND2xp33_ASAP7_75t_R U172 ( .A(n146), .B(n145), .Y(n148) );
  OAI21xp33_ASAP7_75t_R U173 ( .A1(n146), .A2(n145), .B(n148), .Y(n77) );
  NAND3xp33_ASAP7_75t_R U174 ( .A(in_reg[7]), .B(w_reg[6]), .C(n147), .Y(n149)
         );
  NAND2xp33_ASAP7_75t_R U175 ( .A(n149), .B(n148), .Y(n156) );
  NOR2xp33_ASAP7_75t_R U176 ( .A(n151), .B(n150), .Y(n153) );
  INVxp33_ASAP7_75t_R U177 ( .A(in_reg[6]), .Y(n152) );
  NOR3xp33_ASAP7_75t_R U178 ( .A(n153), .B(n152), .C(n154), .Y(n158) );
  A2O1A1Ixp33_ASAP7_75t_R U179 ( .A1(w_reg[7]), .A2(n156), .B(n158), .C(
        in_reg[7]), .Y(n93) );
  NOR2xp33_ASAP7_75t_R U180 ( .A(n155), .B(n154), .Y(n157) );
  FAx1_ASAP7_75t_R U181 ( .A(n158), .B(n157), .CI(n156), .SN(n78) );
  A2O1A1Ixp33_ASAP7_75t_R U182 ( .A1(in_reg[7]), .A2(w_reg[3]), .B(n160), .C(
        n159), .Y(n76) );
  INVxp33_ASAP7_75t_R U183 ( .A(n74), .Y(n163) );
  FAx1_ASAP7_75t_R U184 ( .A(n163), .B(n162), .CI(n161), .SN(n75) );
endmodule

